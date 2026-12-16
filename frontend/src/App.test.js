import { render, screen } from '@testing-library/react';
import App from './App';

jest.mock('axios', () => ({ get: () => Promise.resolve({ data: {} }), post: () => Promise.resolve({ data: {} }) }));

test('renders the upload dropzone', () => {
  render(<App />);
  expect(screen.getByText(/Drop a photo here/i)).toBeInTheDocument();
});
